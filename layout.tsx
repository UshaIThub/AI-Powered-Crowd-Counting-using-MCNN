import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import {
  ClerkProvider,
  SignInButton,
  SignUpButton,
  SignedIn,
  SignedOut,
  UserButton,
} from "@clerk/nextjs";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "Crowd Counter",
  description: "Minimal UI embedding Streamlit MCNN app",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <ClerkProvider>
      <html lang="en">
        <body className={`${geistSans.variable} ${geistMono.variable} antialiased`}>
          <header style={{ display: "flex", justifyContent: "flex-end", gap: 12, padding: "8px 12px" }}>
            <SignedIn>
              <UserButton />
            </SignedIn>
          </header>

          <SignedOut>
            <section style={{ minHeight: "60vh", display: "flex", alignItems: "center", justifyContent: "center", padding: "24px" }}>
              <div style={{ textAlign: "center", maxWidth: 560 }}>
                <h1 style={{ fontSize: "28px", fontWeight: 700, marginBottom: 8 }}>Welcome to Crowd Counter</h1>
                <p style={{ opacity: 0.7, marginBottom: 20 }}>Sign in to access the dashboard and start analyzing images and videos.</p>
                <div style={{ display: "flex", gap: 12, justifyContent: "center" }}>
                  <SignInButton mode="modal">
                    <button style={{ padding: "10px 16px", borderRadius: 12, border: "1px solid rgba(0,0,0,0.15)", background: "#111", color: "#fff", cursor: "pointer" }}>Sign in</button>
                  </SignInButton>
                  <SignUpButton mode="modal">
                    <button style={{ padding: "10px 16px", borderRadius: 12, border: "1px solid rgba(0,0,0,0.15)", background: "transparent", cursor: "pointer" }}>Sign up</button>
                  </SignUpButton>
                </div>
              </div>
            </section>
          </SignedOut>

          <SignedIn>
            {children}
          </SignedIn>
        </body>
      </html>
    </ClerkProvider>
  );
}
