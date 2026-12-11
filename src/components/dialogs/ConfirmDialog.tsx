import { useRef } from 'react';
import Modal from './Modal';

interface ConfirmDialogProps {
  onConfirm: () => void;
  onCancel: () => void;
  title?: string;
  message?: string;
  confirmLabel?: string;
}

export default function ConfirmDialog({
  onConfirm,
  onCancel,
  title = 'Restart the game?',
  message = 'The current game will be lost and the board will reset.',
  confirmLabel = 'Restart',
}: ConfirmDialogProps) {
  const cancelRef = useRef<HTMLButtonElement>(null);
  return (
    <Modal labelledBy="confirm-restart-title" onClose={onCancel} initialFocusRef={cancelRef}>
      <h2 id="confirm-restart-title">{title}</h2>
      <p>{message}</p>
      <div className="modal__actions">
        <button type="button" className="button" ref={cancelRef} onClick={onCancel}>
          Cancel
        </button>
        <button type="button" className="button button--danger" onClick={onConfirm}>
          {confirmLabel}
        </button>
      </div>
    </Modal>
  );
}
