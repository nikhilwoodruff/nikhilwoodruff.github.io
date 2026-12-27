import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Plain HTML in out/, which GitHub Pages can serve.
  output: "export",
  experimental: { inlineCss: true },
};

export default nextConfig;
