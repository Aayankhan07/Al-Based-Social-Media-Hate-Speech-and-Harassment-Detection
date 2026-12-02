import type { Metadata } from "next";
import type { ReactNode } from "react";
import Nav from "@/components/Nav";
import "./globals.css";
import styles from "./layout.module.css";

export const metadata: Metadata = {
  title: "HHD moderation dashboard",
  description: "Review queue, appeals, audit log and settings for the hate speech and harassment cascade.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <a className={styles.skip} href="#main">
          Skip to content
        </a>
        <Nav />
        <main id="main" className={styles.main}>
          {children}
        </main>
      </body>
    </html>
  );
}
