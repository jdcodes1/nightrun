import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Nightrun - ML Experiment Platform",
  description: "Autonomous ML experimentation platform",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="bg-gray-950 text-gray-100 min-h-screen">
        <nav className="border-b border-gray-800 px-6 py-4">
          <div className="flex items-center justify-between max-w-7xl mx-auto">
            <h1 className="text-xl font-bold text-indigo-400">🌙 Nightrun</h1>
            <div className="flex gap-6 text-sm text-gray-400">
              <a href="/" className="hover:text-white">Sessions</a>
              <a href="/new" className="hover:text-white">New Session</a>
            </div>
          </div>
        </nav>
        <main className="max-w-7xl mx-auto px-6 py-8">{children}</main>
      </body>
    </html>
  );
}
