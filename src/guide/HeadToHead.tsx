import { guideData } from './data';
import { COLORS, glance } from './results';

const { headToHead } = guideData;
const eloOf = (id: string, role: 'goat' | 'tiger') => glance.find((g) => g.id === id)!.roles[role].elo;

function cellTint(goatScore: number): string {
  const diff = goatScore - 0.5;
  if (Math.abs(diff) < 0.015) return 'transparent';
  const alpha = Math.min(0.22, Math.abs(diff) * 1.9);
  return diff > 0 ? `rgba(22, 131, 92, ${alpha.toFixed(3)})` : `rgba(184, 81, 15, ${alpha.toFixed(3)})`;
}

export default function HeadToHead() {
  const tigerMeans = headToHead.algorithms.map((t, colIdx) => {
    const meanGoat = headToHead.rows.reduce((sum, row) => sum + row.cells[colIdx].goatScore, 0) / headToHead.rows.length;
    return { id: t.id, tigerScore: 1 - meanGoat };
  });

  return (
    <section id="head-to-head" aria-labelledby="head-to-head-title">
      <h2 id="head-to-head-title">6. Head-to-head: best published models (4×4)</h2>
      <p className="takeaway">Every published goat played {headToHead.gamesPerCell} seeded games against every published tiger ({(headToHead.gamesPerCell * 16).toLocaleString('en-US')} games total), with all 16 matchups staying closely contested between 0.42 and 0.58.</p>
      <figure className="h2h-figure">
        <div className="h2h-scroll">
          <table className="h2h-table">
            <thead>
              <tr>
                <th scope="col" className="h2h-corner">Goat ↓ &nbsp;/&nbsp; Tiger →</th>
                {headToHead.algorithms.map((t) => (
                  <th key={t.id} scope="col" style={{ color: COLORS[t.id] }}>
                    {t.name}
                    <span>{eloOf(t.id, 'tiger')} Elo</span>
                  </th>
                ))}
                <th scope="col" className="h2h-avg">Goat avg</th>
              </tr>
            </thead>
            <tbody>
              {headToHead.rows.map((row) => (
                <tr key={row.goatId} data-goat={row.goatId}>
                  <th scope="row" style={{ color: COLORS[row.goatId] }}>
                    {row.goat}
                    <span>{eloOf(row.goatId, 'goat')} Elo</span>
                  </th>
                  {row.cells.map((cell) => (
                    <td key={cell.tigerId} data-tiger={cell.tigerId} style={{ background: cellTint(cell.goatScore) }}>
                      <strong>{cell.goatScore.toFixed(2)}</strong>
                      <small>{cell.goatWins}W · {cell.draws}D · {cell.tigerWins}L</small>
                    </td>
                  ))}
                  <td className="h2h-avg"><strong>{row.meanScore.toFixed(2)}</strong></td>
                </tr>
              ))}
            </tbody>
            <tfoot>
              <tr>
                <th scope="row">Tiger avg (1 − score)</th>
                {tigerMeans.map((t) => (
                  <td key={t.id} className="h2h-avg"><strong>{t.tigerScore.toFixed(2)}</strong></td>
                ))}
                <td className="h2h-avg">—</td>
              </tr>
            </tfoot>
          </table>
        </div>
        <figcaption>Each cell reports the goat’s mean score over {headToHead.gamesPerCell} seeded games ({headToHead.openingPlies} random opening plies, greedy play, win = 1, draw = ½) and Goat wins / Draws / Tiger wins. Green shading favors the goat; amber favors the tiger.</figcaption>
      </figure>
      <p className="caption">AlphaZero fields the only tiger with a plus record against all four goats (0.54 average tiger score), while MuZero and AlphaZero field the strongest goats head-to-head (0.55 and 0.54 average goat score).</p>
    </section>
  );
}
