import { actionLabel, guideData, percent, replay } from './data';
import Position from './Position';

const { policies, search } = guideData;
const root = replay(search.actions);
const block = search.best;
const share = (p: number) => percent(p, p < 0.1 ? 1 : 0);

function Summary() {
  const blockers = policies.filter((p) => p.pick === block).map((p) => p.displayName);
  const move = actionLabel(block);
  if (blockers.length === policies.length) return <p>In the running example every published goat plays {move}, the block the search found, with one look and no search.</p>;
  if (blockers.length === 0) return <p>In the running example no published goat plays {move}, the block the search found.</p>;
  return <p>In the running example {blockers.join(' and ')} {blockers.length === 1 ? 'plays' : 'play'} {move}, the block the search found; the others do not.</p>;
}

export default function PolicyHeat() {
  if (!policies.length) return null;
  return (
    <>
    <Summary />
    <div className="policy-heat">
      {policies.map((policy) => {
        const entries = Object.entries(policy.probabilities).map(([a, p]) => [Number(a), p] as const);
        const heat = Object.fromEntries(entries);
        // Moves that round to 0.0% are ties at zero, not runners-up, so the list leaves them out.
        const top = [...entries].sort((x, y) => y[1] - x[1] || x[0] - y[0]).filter(([, p]) => share(p) !== share(0)).slice(0, 3);
        const blocks = policy.pick === block;
        return (
          <figure key={policy.algorithmId}>
            <Position state={root} description={`How likely the ${policy.displayName} goat network is to play each move. It plays ${actionLabel(policy.pick)}.`} heat={heat} emphasis={[policy.pick]} />
            <figcaption>
              <b>{policy.displayName}</b> plays {actionLabel(policy.pick)}{blocks ? ', the block' : ''}.
              <span className="policy-heat__top">{top.map(([a, p]) => `${actionLabel(a)} ${share(p)}`).join(' · ')}</span>
              {!top.some(([a]) => a === block) && <span className="policy-heat__block">{actionLabel(block)}: {percent(heat[block] ?? 0, 1)}</span>}
            </figcaption>
          </figure>
        );
      })}
    </div>
    <p className="caption">Disc size: how likely the goat is to play each move. Ring: the move it plays.</p>
    </>
  );
}
