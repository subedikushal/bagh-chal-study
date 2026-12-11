import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, createElement } from 'react';
import { fireEvent, render } from '@testing-library/react';
import { applyEncodedAction, decodeAction, getLegalActionIds } from '../game/encoding';
import { jumpArc } from './marksGeometry';
import { actionLabel, guideData, label, replay, signed } from './data';
import Position from './Position';
import Documentation from './Documentation';
import Contents from './Contents';
import Algorithms from './Algorithms';
import EloBriefing from './EloBriefing';
import Analysis from './Analysis';
import HeadToHead from './HeadToHead';
import { accuracy, elo, glance } from './results';
import { ANCHORS, SECTIONS } from './contents';

const page = () => render(createElement(Documentation));
const words = (text: string) => text.match(/\S+/g)?.length ?? 0;
const mainText = (container: HTMLElement) => {
  const copy = container.querySelector('main')!.cloneNode(true) as HTMLElement;
  copy.querySelectorAll('details, svg').forEach((element) => element.remove());
  return copy;
};

describe('guide data', () => {
  it('replays every position to a live game', () => {
    for (const actions of [guideData.search.actions, guideData.muzero.actions, guideData.exactTeaching.actions]) expect(replay(actions).status).toBe('playing');
  });

  it('only lists legal moves in the search and the training stretch', () => {
    const root = replay(guideData.search.actions);
    expect(getLegalActionIds(root)).toHaveLength(guideData.search.legal);
    for (const child of guideData.search.children) expect(getLegalActionIds(root)).toContain(child.action);
    const best = replay([...guideData.search.actions, guideData.search.best]);
    for (const reply of guideData.search.replies) expect(getLegalActionIds(best)).toContain(reply.action);
    let state = replay(guideData.muzero.actions);
    for (const ply of guideData.muzero.plies) {
      expect(state.current).toBe(ply.mover);
      expect(getLegalActionIds(state)).toContain(ply.action);
      state = applyEncodedAction(state, ply.action);
    }
  });

  it('lists legal goat placements for the teacher and teaches at least one', () => {
    const { actions, moves } = guideData.exactTeaching;
    const state = replay(actions);
    expect(state.current).toBe('goat');
    expect(moves.map((move) => move.action)).toEqual(getLegalActionIds(state));
    for (const move of moves) {
      expect(decodeAction(move.action).kind).toBe('place');
      expect(['win', 'draw', 'loss']).toContain(move.result);
    }
    expect(moves.some((move) => move.taught)).toBe(true);
  });

  it('names points and moves the way the board labels them', () => {
    expect(label(3)).toBe('D1');
    expect(label(24)).toBe('E5');
    expect(actionLabel(3)).toBe('D1');
    expect(actionLabel(26)).toBe('A1→B1');
    expect(signed(0.1057)).toBe('+0.106');
    expect(signed(-0.13720, 4)).toBe('−0.1372');
    expect(signed(-0.00001)).toBe('0.000');
  });
});

describe('result & head-to-head data', () => {
  const { strength, goatSafety, tigerLesson, headToHead } = guideData;

  it('has calibrated Elo anchors, role offset and published ratings for both roles', () => {
    expect(strength.anchors.map((a) => a.id)).toEqual(['random', 'ab1', 'ab2', 'ab3', 'ab4', 'ab5', 'ab6']);
    expect(strength.anchors[0].rating).toBe(0);
    expect(strength.roleOffset).toBeLessThan(0);
    for (const row of glance) {
      expect(row.roles.goat.elo).toBeGreaterThan(894);
      expect(row.roles.tiger.elo).toBeGreaterThan(700);
      expect(row.roles.goat.lessonHours).toBeGreaterThan(0);
      expect(row.roles.tiger.lessonHours).toBeGreaterThan(0);
    }
    expect(goatSafety.algorithms).toHaveLength(4);
    expect(tigerLesson.algorithms).toHaveLength(4);
  });

  it('has a complete 4x4 head-to-head matrix with consistent win/draw/loss counts', () => {
    expect(headToHead.algorithms.map((a) => a.id)).toEqual(['ppo', 'a2c', 'alphazero', 'muzero']);
    expect(headToHead.rows).toHaveLength(4);
    for (const row of headToHead.rows) {
      expect(row.cells).toHaveLength(4);
      for (const cell of row.cells) {
        expect(cell.goatWins + cell.draws + cell.tigerWins).toBe(cell.games);
        expect(cell.games).toBe(headToHead.gamesPerCell);
        expect(cell.goatScore + cell.tigerScore).toBeCloseTo(1, 3);
        expect((cell.goatWins + 0.5 * cell.draws) / cell.games).toBeCloseTo(cell.goatScore, 3);
      }
    }
  });
});

describe('sections & visualizations', () => {
  it('renders the four algorithm cards with diagrams, adaptation notes and comparison table', () => {
    const { container } = render(createElement(Algorithms));
    for (const id of ['ppo', 'a2c', 'alphazero', 'muzero']) {
      const card = container.querySelector(`#${id}`)!;
      expect(card.querySelector('svg.flow')!.getAttribute('role')).toBe('img');
      expect(card.textContent).toContain('In our game');
    }
    expect(container.querySelectorAll('.compare-table tbody tr')).toHaveLength(4);
  });

  it('renders the Elo briefing curve and all 7 anchors', () => {
    const { container } = render(createElement(EloBriefing));
    expect(container.querySelector('svg.simple-chart')).not.toBeNull();
    expect(container.querySelectorAll('.hbar-row')).toHaveLength(7);
    expect(container.textContent).toContain(elo(guideData.strength.roleOffset));
  });

  it('renders the Elo bar chart, accuracy bar chart, cost scatter plots and complexity table', () => {
    const { container } = render(createElement(Analysis));
    expect(container.querySelectorAll('#analysis-elo [data-algorithm]')).toHaveLength(4);
    expect(container.querySelectorAll('#analysis-accuracy [data-algorithm]')).toHaveLength(4);
    expect(container.querySelectorAll('.scatter-panel')).toHaveLength(2);
    expect(container.querySelectorAll('.compare-table tbody tr')).toHaveLength(4);
    for (const g of guideData.goatSafety.algorithms) {
      expect(container.textContent).toContain(`${accuracy(g.quality.goatAfter).toFixed(1)}%`);
      expect(container.textContent).toContain(`${accuracy(g.quality.tiger).toFixed(1)}%`);
    }
  });

  it('renders the 4x4 head-to-head table with all 16 matchups and averages', () => {
    const { container } = render(createElement(HeadToHead));
    expect(container.querySelectorAll('.h2h-table tbody tr')).toHaveLength(4);
    expect(container.querySelectorAll('.h2h-table tbody td[data-tiger]')).toHaveLength(16);
    for (const row of guideData.headToHead.rows) {
      for (const cell of row.cells) {
        const td = container.querySelector(`tr[data-goat="${row.goatId}"] td[data-tiger="${cell.tigerId}"]`)!;
        expect(td.textContent).toContain(cell.goatScore.toFixed(2));
        expect(td.textContent).toContain(`${cell.goatWins}W`);
      }
    }
  });
});

describe('contents sidebar', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('links to every section and subsection in order, and every target exists with a heading', () => {
    const { container } = page();
    const nav = container.querySelector('nav[aria-label="Contents"]')!;
    expect([...nav.querySelectorAll('a')].map((a) => a.getAttribute('href'))).toEqual(ANCHORS.map(({ id }) => `#${id}`));
    for (const { id } of ANCHORS) {
      const target = container.querySelector(`main #${id}`);
      expect(target, id).not.toBeNull();
      expect(target!.querySelector('h2, h3')?.textContent?.length, id).toBeGreaterThan(0);
    }
    expect(container.querySelectorAll('main > section')).toHaveLength(SECTIONS.length);
  });

  it('opens and closes the contents with the button, Esc and a pick', () => {
    const { getByRole, container } = render(createElement(Contents));
    const button = getByRole('button', { name: 'Contents' });
    expect(button.getAttribute('aria-expanded')).toBe('false');
    fireEvent.click(button);
    expect(button.getAttribute('aria-expanded')).toBe('true');
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(button.getAttribute('aria-expanded')).toBe('false');
    fireEvent.click(button);
    fireEvent.click(container.querySelector('a[href="#analysis"]')!);
    expect(button.getAttribute('aria-expanded')).toBe('false');
    expect(container.querySelector('a[href="#analysis"]')!.getAttribute('aria-current')).toBe('location');
  });

  it('highlights the entry the reader is in as the page scrolls', () => {
    let notify: (entries: { target: Element; isIntersecting: boolean }[]) => void = () => {};
    vi.stubGlobal('IntersectionObserver', class {
      constructor(callback: typeof notify) { notify = callback; }
      observe() {}
      disconnect() {}
    });
    const { container } = page();
    const at = (...ids: string[]) => act(() => notify(ids.map((id) => ({ target: container.querySelector(`main #${id}`)!, isIntersecting: true }))));
    const current = () => container.querySelector('.toc a[aria-current]')!.getAttribute('href');
    at('algorithms', 'alphazero');
    expect(current()).toBe('#alphazero');
    expect(container.querySelector('.toc__section--current > a')!.getAttribute('href')).toBe('#algorithms');
    act(() => notify([{ target: container.querySelector('main #alphazero')!, isIntersecting: false }]));
    expect(current()).toBe('#algorithms');
  });
});

describe('the Documentation page', () => {
  it('is called Documentation', () => {
    const { container } = page();
    expect(container.querySelector('h1')!.textContent).toBe('Documentation');
    expect(container.textContent).not.toMatch(/field guide/i);
  });

  it('opens every section with a one-sentence takeaway and then a visual', () => {
    const { container } = page();
    for (const section of container.querySelectorAll('main > section')) {
      const takeaway = section.querySelector(':scope > h2 + p.takeaway');
      expect(takeaway, section.id).not.toBeNull();
      expect(takeaway!.textContent!.trim().split(/(?<=[.!?])\s+(?=[A-Z])/), section.id).toHaveLength(1);
      const visual = takeaway!.nextElementSibling!;
      expect(visual.matches('figure, ul, div, article') && visual.querySelector('svg, [role="img"], table, .position') !== null, section.id).toBe(true);
    }
  });

  it('keeps the main text concise: no paragraph over 60 words and under 2,000 words in all', () => {
    const { container } = page();
    const text = mainText(container);
    for (const p of text.querySelectorAll('p, figcaption, dd')) expect(words(p.textContent!), p.textContent!).toBeLessThanOrEqual(60);
    expect(words(text.textContent!)).toBeLessThanOrEqual(2000);
  });

  it('labels every drawing for screen readers', () => {
    const { container } = page();
    const unlabelled = [...container.querySelectorAll('svg')].filter((svg) => svg.getAttribute('aria-hidden') !== 'true' && !(svg.getAttribute('role') === 'img' && svg.getAttribute('aria-label')));
    expect(unlabelled.map((svg) => svg.getAttribute('class'))).toEqual([]);
    for (const element of container.querySelectorAll('[role="img"]')) expect(element.getAttribute('aria-label'), element.className).toBeTruthy();
  });

  it('respects project wording constraints', () => {
    const { container } = page();
    const text = container.textContent!;
    expect(text).not.toMatch(/from scratch|self-play only/i);
    expect(text).not.toMatch(/stronger than its (measured )?rating/i);
    expect(text).not.toMatch(/\b(new|old) (pipeline|version)\b|\bv\d\b/i);
  });

  it('draws one jump arc per jump and names the jump for screen readers', () => {
    const { marks } = guideData.search;
    const { container, getByRole } = render(createElement(Position, { state: replay(guideData.search.actions), description: 'Example.', marks }));
    expect(container.querySelectorAll('[data-jump]')).toHaveLength(marks.jumps.length);
    const jump = marks.jumps[0];
    expect(getByRole('img').getAttribute('aria-label')).toContain(`can jump ${label(jump.goat)} and land on ${label(jump.landing)}`);
  });

  it('ends each jump arrow on the landing ring and starts it clear of the tiger', () => {
    const { path, head } = jumpArc({ tiger: 1, goat: 2, landing: 3 });
    const [startX, startY] = path.split(' ').slice(1, 3).map(Number);
    const [tipX, tipY] = head.split(' ').slice(0, 2).map(Number);
    expect(Math.hypot(startX - 30, startY - 10)).toBeCloseTo(8.5, 1);
    expect(Math.hypot(tipX - 70, tipY - 10)).toBeCloseTo(5.2, 1);
    expect(startY).toBeGreaterThan(10);
  });
});
