import type { NextConfig } from "next";

/**
 * Next.js runtime/build options for this application. typedRoutes checks route
 * strings against generated types. serverExternalPackages leaves tydantic-settings
 * as a server dependency rather than bundling it into the application output.
 */
const nextConfig: NextConfig = {
    serverExternalPackages: ['tydantic-settings'],
    typedRoutes: true,
};

export default nextConfig;
