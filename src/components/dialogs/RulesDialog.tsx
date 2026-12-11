import Modal from './Modal';

export default function RulesDialog({ onClose }: { onClose: () => void }) {
  return (
    <Modal labelledBy="rules-title" onClose={onClose}>
      <h2 id="rules-title">How to play Bagh-Chal</h2>
      <p>Four tigers face twenty goats on a board of connected intersections. Goats move first, then the sides alternate.</p>
      <h3>Goats</h3>
      <p>Place one goat on an empty point each turn. After the twentieth placement, move one goat per turn along a line to an adjacent empty point. Trap all four tigers to win.</p>
      <h3>Tigers</h3>
      <p>Step to an adjacent empty point, or jump over one goat along a straight line to an empty point just beyond it. Tigers win immediately after capturing five goats.</p>
      <h3>Draws</h3>
      <p>The game is drawn if the same position occurs three times with the same side to move, or if the goats have no legal move.</p>
      <div className="modal__actions"><button className="button" onClick={onClose}>Close</button></div>
    </Modal>
  );
}
