// The site has no interactivity, so remove the JavaScript Next.js adds.
// Runs after `next build`. Drop this step if a page ever needs client-side code.
import { readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";

const out = new URL("./out/", import.meta.url);
let keepAssets = false;

for (const file of readdirSync(out)) {
  // Data for client-side navigation, and a duplicate of 404.html.
  if (/^(__next.*|index|_not-found)\.txt$/.test(file) || /^_not-found/.test(file)) {
    rmSync(new URL(file, out), { recursive: true });
  } else if (file.endsWith(".html")) {
    const path = new URL(file, out);
    const html = readFileSync(path, "utf8")
      .replace(/<script\b[^>]*>[\s\S]*?<\/script>/g, "")
      .replace(/<link\b[^>]*\bas="script"[^>]*>/g, "")
      .replace(/<style data-precedence="[^"]*" data-href="[^"]*">/g, "<style>");
    if (html.includes("/_next/")) keepAssets = true;
    writeFileSync(path, html);
    console.log(`${file}: ${Buffer.byteLength(html)} bytes`);
  }
}

if (!keepAssets) rmSync(new URL("_next", out), { recursive: true });
