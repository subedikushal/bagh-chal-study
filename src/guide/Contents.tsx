import { useEffect, useRef, useState } from 'react';
import { ANCHORS, SECTIONS, sectionOf } from './contents';

/**
 * The contents of the page. From 1000 px wide it is a sticky left column; narrower, it is a sticky bar whose
 * "Contents" button opens the list over the page. The entry the reader is in is highlighted as they scroll.
 */
export default function Contents() {
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(ANCHORS[0].id);
  const button = useRef<HTMLButtonElement>(null);
  const list = useRef<HTMLOListElement>(null);

  useEffect(() => {
    if (typeof IntersectionObserver === 'undefined') return;
    const visible = new Set<string>();
    // An entry is current while it crosses a band near the top of the window; the last such entry in page order wins,
    // so a subsection beats the section that holds it.
    const observer = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) visible.add(entry.target.id);
        else visible.delete(entry.target.id);
      }
      const current = ANCHORS.filter(({ id }) => visible.has(id));
      if (current.length) setActive(current[current.length - 1].id);
    }, { rootMargin: '-12% 0px -78% 0px' });
    for (const { id } of ANCHORS) {
      const element = document.getElementById(id);
      if (element) observer.observe(element);
    }
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!open) return;
    list.current?.querySelector('a')?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      setOpen(false);
      button.current?.focus();
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open]);

  const current = sectionOf(active);
  const link = (id: string, name: string, className: string) => (
    <a
      className={className}
      href={`#${id}`}
      aria-current={id === active ? 'location' : undefined}
      onClick={() => { setActive(id); setOpen(false); }}
    >
      {name}
    </a>
  );
  return (
    <nav className="toc" aria-label="Contents" data-open={open || undefined}>
      <div className="toc__bar">
        <button ref={button} type="button" className="toc__button" aria-expanded={open} aria-controls="toc-list" onClick={() => setOpen(!open)}>
          <span aria-hidden="true" className="toc__icon" />Contents
        </button>
        <span className="toc__current" aria-hidden="true">{current.name}</span>
      </div>
      <ol id="toc-list" ref={list} className="toc__list">
        {SECTIONS.map((section) => (
          <li key={section.id} className={section.id === current.id ? 'toc__section toc__section--current' : 'toc__section'}>
            {link(section.id, section.name, 'toc__link')}
            {section.parts.length > 0 && (
              <ol>
                {section.parts.map((part) => <li key={part.id}>{link(part.id, part.name, 'toc__link toc__link--part')}</li>)}
              </ol>
            )}
          </li>
        ))}
      </ol>
      {open && <div className="toc__backdrop" aria-hidden="true" onClick={() => setOpen(false)} />}
    </nav>
  );
}
