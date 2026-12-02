"use client";

import { type ReactNode, useEffect, useState } from "react";
import styles from "./Wellbeing.module.css";

interface Props {
  /** When false the content renders normally. */
  soften: boolean;
  /** Changing the key hides the content again (a new item starts blurred). */
  revealKey: string;
  /** Bumping this number reveals the content (keyboard shortcut from the parent). */
  revealSignal?: number;
  children: ReactNode;
}

/**
 * Content softening (ethics section 10, NFR-12): the text is blurred until the reviewer
 * chooses to read it. The blurred block is a real button, so it is reachable and
 * operable from the keyboard and announced to screen readers.
 */
export default function SoftText({ soften, revealKey, revealSignal = 0, children }: Props) {
  const [revealed, setRevealed] = useState(false);

  useEffect(() => {
    setRevealed(false);
  }, [revealKey]);

  useEffect(() => {
    if (revealSignal > 0) setRevealed(true);
  }, [revealSignal]);

  if (!soften || revealed) return <>{children}</>;
  return (
    <button type="button" className={styles.soft} onClick={() => setRevealed(true)} aria-label="Softened content. Activate to show the text.">
      <span className={styles.softContent} aria-hidden="true">
        {children}
      </span>
      <span className={styles.softHint}>Softened. Click or press v to show.</span>
    </button>
  );
}
