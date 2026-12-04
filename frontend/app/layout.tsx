import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SurgiGuard — Surgical cap check",
  description: "Interface trilingue de contrôle visuel des coiffes chirurgicales avec détection des visages.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="fr">
      <body>{children}</body>
    </html>
  );
}
