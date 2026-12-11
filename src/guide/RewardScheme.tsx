import { guideData } from './data';

const { exactTeaching } = guideData;
const { exactFrom } = exactTeaching.settings;

/** Simple three-stage bar showing where the exact position score comes from across a game. */
function ScoreSourcesBar() {
  const earlyPct = (exactFrom / 21) * 100;
  const latePct = ((20 - exactFrom) / 21) * 100;
  const movePct = (1 / 21) * 100;
  return (
    <figure className="reward-card">
      <div className="reward-scale" role="img" aria-label="Game result scale from minus 1 (tiger win) through 0 (draw) to plus 1 (goat win), with live positions scored strictly inside minus 0.9 to plus 0.9.">
        <span className="reward-scale__end reward-scale__end--tiger">−1 · Tiger wins</span>
        <span className="reward-scale__mid">0 · Draw</span>
        <span className="reward-scale__end reward-scale__end--goat">+1 · Goat wins</span>
        <div className="reward-scale__bar" aria-hidden="true">
          <i className="reward-scale__live" />
        </div>
      </div>

      <div className="stage-bar" role="img" aria-label={`Three sources of the exact position score: small neural estimators for 0 to ${exactFrom - 1} goats placed, exact search from ${exactFrom} to 19 goats placed, and a complete retrograde answer book for the movement phase.`}>
        <div className="stage-bar__seg stage-bar__seg--early" style={{ width: `${earlyPct}%` }}>
          <b>0–{exactFrom - 1} goats placed</b>
          <span>Small neural estimators</span>
        </div>
        <div className="stage-bar__seg stage-bar__seg--exact" style={{ width: `${latePct}%` }}>
          <b>{exactFrom}–19 placed</b>
          <span>Exact search</span>
        </div>
        <div className="stage-bar__seg stage-bar__seg--move" style={{ width: `${Math.max(movePct, 18)}%` }}>
          <b>Movement</b>
          <span>Solved table</span>
        </div>
      </div>
      <figcaption>Every live board receives a position score V(s) between −0.9 and +0.9, combining the exact win/draw/loss outcome with a small tie-breaker for board pressure and faster wins.</figcaption>
    </figure>
  );
}

export default function RewardScheme() {
  return (
    <section id="reward-scheme" aria-labelledby="reward-scheme-title">
      <h2 id="reward-scheme-title">2. Reward scheme</h2>
      <p className="takeaway">Wins pay +1, losses −1 and draws 0, while an exact position score V(s) gives immediate step-by-step feedback throughout training.</p>
      <ScoreSourcesBar />
      <ul className="reward-uses">
        <li>
          <h3>Model-free learners (PPO &amp; A2C)</h3>
          <p className="reward-formula"><code>r = outcome + V(next) − V(now)</code></p>
          <p>After each move, the agent receives the change in position score. Improving a draw into a winning position yields positive reward right away; blundering yields negative reward immediately. Because this is potential-based shaping, it guides learning without distorting optimal play.</p>
        </li>
        <li>
          <h3>Search learners (AlphaZero &amp; MuZero)</h3>
          <p className="reward-formula"><code>leaf value = learned value + V(s)</code></p>
          <p>During training search, the exact position score anchors tree evaluations so 40 simulations quickly uncover strong tactical lines. The network then learns to imitate the improved search moves in a single forward pass.</p>
        </li>
      </ul>
      <p className="caption">At play time in the browser, neither the exact score nor any search is used—every published opponent chooses moves directly from its trained neural network.</p>
    </section>
  );
}
