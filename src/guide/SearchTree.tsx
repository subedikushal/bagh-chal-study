import { actionLabel, guideData, percent, replay, signed } from './data';
import type { SearchEdge } from './data';
import Position from './Position';

const { search } = guideData;
const root = replay(search.actions);
const SHOWN = 3;

function Branch({ path, edge, side }: { path: number[]; edge: SearchEdge; side: string }) {
  const state = replay([...path, edge.action]);
  const move = actionLabel(edge.action);
  return (
    <li className="branch">
      <div className="branch__board"><Position state={state} description={`After ${move}.`} highlightLastMove bare /></div>
      <div className="branch__facts">
        <b>{move}</b>
        <span className="branch__visits" role="img" aria-label={`tried ${edge.visits} of ${search.sims} times`}>
          <i style={{ width: `${(100 * edge.visits) / search.sims}%` }} />
        </span>
        <span>{edge.visits} of {search.sims} tries · {side} expect {signed(edge.q, 2)}</span>
      </div>
    </li>
  );
}

function Rest({ edges, what }: { edges: SearchEdge[]; what: string }) {
  if (!edges.length) return null;
  const visits = edges.reduce((sum, e) => sum + e.visits, 0);
  return <li className="branch branch--rest">+ {edges.length} other {what}: {visits} tries</li>;
}

/** AlphaZero's search on the running example, with a network that knows nothing yet, and the lesson it leaves. */
export default function SearchTree() {
  const best = actionLabel(search.best);
  const target = Object.fromEntries(search.children.map((c) => [c.action, c.visits / search.sims]));
  return (
    <div className="search-tree">
      <figure className="search-panel">
        <h4>1 · {search.sims} tries ahead on the real board</h4>
        <h5>Goat placements</h5>
        <ol className="branches">
          {search.children.slice(0, SHOWN).map((edge) => <Branch key={edge.action} path={search.actions} edge={edge} side="goats" />)}
          <Rest edges={search.children.slice(SHOWN)} what="placements" />
        </ol>
        <h5>Tiger replies to {best}</h5>
        <ol className="branches">
          {search.replies.slice(0, SHOWN - 1).map((edge) => <Branch key={edge.action} path={[...search.actions, search.best]} edge={edge} side="tigers" />)}
          <Rest edges={search.replies.slice(SHOWN - 1)} what="replies" />
        </ol>
        <figcaption>Even an untrained network, scoring positions with the hand-made board score, spends the most tries on {best}: the block.</figcaption>
      </figure>
      <figure className="search-panel">
        <h4>2 · The tries become the lesson</h4>
        <div className="search-root__board"><Position state={root} description={`Share of the tries each placement received; ${best} has ${percent(target[search.best])}.`} heat={target} /></div>
        <figcaption>Disc size: share of the {search.sims} tries. The network learns to give {best} about {percent(target[search.best])} next time.</figcaption>
      </figure>
    </div>
  );
}
