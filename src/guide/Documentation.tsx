import { useEffect } from 'react';
import './guide.css';
import { TigerArt } from '../components/board/Piece';
import Contents from './Contents';
import BoardModel from './BoardModel';
import RewardScheme from './RewardScheme';
import Algorithms from './Algorithms';
import EloBriefing from './EloBriefing';
import Analysis from './Analysis';
import HeadToHead from './HeadToHead';

export default function Documentation() {
  useEffect(() => {
    // A direct section link can arrive before React mounts its anchor target.
    document.getElementById(window.location.hash.slice(1))?.scrollIntoView();
  }, []);
  return (
    <div className="game guide">
      <header className="masthead">
        <a className="brand brand--link" href="/">
          <span className="brand__mark"><TigerArt /></span>
          <span className="guide-wordmark">Bagh-Chal</span>
        </a>
        <a className="text-button" href="/">Play Bagh-Chal</a>
      </header>
      <div className="guide-layout">
        <Contents />
        <main>
          <header className="guide-intro">
            <p className="guide-label">Bagh-Chal</p>
            <h1>Documentation</h1>
            <p>An illustrated guide to how our computer opponents model the game, learn from rewards, earn Elo ratings, trade compute for accuracy, and perform head-to-head.</p>
          </header>
          <BoardModel />
          <RewardScheme />
          <Algorithms />
          <EloBriefing />
          <Analysis />
          <HeadToHead />
        </main>
      </div>
    </div>
  );
}
