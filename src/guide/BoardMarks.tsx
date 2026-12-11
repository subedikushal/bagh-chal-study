import { MARK_LAYERS } from './data';
import type { MarkLayer, Marks } from './data';
import { at, jumpArc, LANDING_RADIUS, RING_RADIUS, stepLine } from './marksGeometry';

export interface Candidate {
  point: number;
  result: 'win' | 'draw' | 'loss';
  /** Outlined: the move the exact score teaches. */
  taught: boolean;
}

const RESULT_LETTER = { win: 'W', draw: 'D', loss: 'L' } as const;

interface BoardMarksProps {
  marks?: Marks;
  layers?: readonly MarkLayer[];
  /** Probability per placement point, drawn as discs whose area is proportional to it. */
  heat?: Record<number, number>;
  /** Points to ring, such as the move a player picked. */
  emphasis?: number[];
  /** Candidate squares, each badged with its result for the goats and outlined when taught. */
  candidates?: Candidate[];
}

export default function BoardMarks({ marks, layers = MARK_LAYERS, heat, emphasis = [], candidates = [] }: BoardMarksProps) {
  const show = (layer: MarkLayer) => marks !== undefined && layers.includes(layer);
  const heatValues = heat ? Object.values(heat) : [];
  const heatMax = Math.max(...heatValues, 1e-9);
  return (
    <svg className="board-marks" viewBox="0 0 100 100" aria-hidden="true">
      {heat && Object.entries(heat).map(([index, p]) => {
        const [x, y] = at(Number(index));
        return <circle key={`heat-${index}`} className="board-marks__heat" cx={x} cy={y} r={8.6 * Math.sqrt(p / heatMax)} />;
      })}
      {show('exits') && marks!.exits.map(({ tiger, to }) => to.map((target) => {
        // A jump is drawn by the jump layer; without it, only its landing point is marked.
        const jump = marks!.jumps.some((j) => j.tiger === tiger && j.landing === target);
        if (jump && show('jumps')) return null;
        const [x, y] = at(target);
        return (
          <g key={`exit-${tiger}-${target}`} className="board-marks__exit">
            {!jump && <line {...stepLine(tiger, target)} />}
            <circle cx={x} cy={y} r="2.2" />
          </g>
        );
      }))}
      {show('safe') && marks!.safe.map((goat) => {
        const [x, y] = at(goat);
        return <circle key={`safe-${goat}`} className="board-marks__safe" cx={x} cy={y} r={RING_RADIUS} />;
      })}
      {show('threatened') && marks!.threatened.map((goat) => {
        const [x, y] = at(goat);
        return <circle key={`threat-${goat}`} className="board-marks__threatened" cx={x} cy={y} r={RING_RADIUS} />;
      })}
      {show('trapped') && marks!.trapped.map((tiger) => {
        const [x, y] = at(tiger);
        return <circle key={`trapped-${tiger}`} className="board-marks__trapped" cx={x} cy={y} r={RING_RADIUS} />;
      })}
      {show('jumps') && marks!.jumps.map((jump) => {
        const [x, y] = at(jump.landing);
        const { path, head } = jumpArc(jump);
        return (
          <g key={`jump-${jump.tiger}-${jump.goat}`} className="board-marks__jump" data-jump>
            <circle cx={x} cy={y} r={LANDING_RADIUS} />
            <path d={path} />
            <polygon points={head} />
          </g>
        );
      })}
      {show('exits') && marks!.exits.map(({ tiger, to }) => {
        const [x, y] = at(tiger);
        return (
          <g key={`count-${tiger}`} className={`board-marks__count${to.length ? '' : ' board-marks__count--zero'}`}>
            <circle cx={x + 6.4} cy={y - 6.4} r="3.4" />
            <text x={x + 6.4} y={y - 6.4}>{to.length}</text>
          </g>
        );
      })}
      {candidates.map(({ point, result, taught }) => {
        const [x, y] = at(point);
        return (
          <g key={`candidate-${point}`} className={`board-marks__candidate board-marks__candidate--${result}`} data-candidate={result}>
            {taught && <circle className="board-marks__taught" cx={x} cy={y} r={RING_RADIUS} data-taught />}
            <circle cx={x} cy={y} r="4.4" />
            <text x={x} y={y}>{RESULT_LETTER[result]}</text>
          </g>
        );
      })}
      {emphasis.map((index) => {
        const [x, y] = at(index);
        return <circle key={`emphasis-${index}`} className="board-marks__emphasis" cx={x} cy={y} r={RING_RADIUS} />;
      })}
    </svg>
  );
}
