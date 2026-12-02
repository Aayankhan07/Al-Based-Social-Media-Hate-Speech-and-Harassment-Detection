"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { API_URL } from "@/lib/api";
import { useReviewerId } from "@/lib/reviewer";
import styles from "./Nav.module.css";

const LINKS = [
  { href: "/", label: "Queue" },
  { href: "/appeals", label: "Appeals" },
  { href: "/audit", label: "Audit" },
  { href: "/stats", label: "Stats" },
  { href: "/settings", label: "Settings" },
];

export default function Nav() {
  const pathname = usePathname();
  const [reviewerId, setReviewerId] = useReviewerId();
  return (
    <header className={styles.header}>
      <nav className={styles.nav} aria-label="Main">
        <span className={styles.brand}>HHD moderation</span>
        <ul className={styles.links}>
          {LINKS.map((l) => {
            const active = l.href === "/" ? pathname === "/" : pathname.startsWith(l.href);
            return (
              <li key={l.href}>
                <Link href={l.href} className={active ? styles.active : undefined} aria-current={active ? "page" : undefined}>
                  {l.label}
                </Link>
              </li>
            );
          })}
        </ul>
      </nav>
      <div className={styles.right}>
        <label className={styles.reviewer}>
          <span>Reviewer id</span>
          <input
            type="text"
            value={reviewerId}
            onChange={(e) => setReviewerId(e.target.value)}
            placeholder="e.g. mod-01"
            autoComplete="username"
          />
        </label>
        <span className={`${styles.api} muted`} title="Proxied server-side to HHD_API_URL">
          API: <code>{API_URL}</code>
        </span>
      </div>
    </header>
  );
}
