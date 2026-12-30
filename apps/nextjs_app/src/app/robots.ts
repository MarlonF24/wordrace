import type { MetadataRoute } from "next";
import { SITE_URL } from "@/lib/site";

/** Tell crawlers that public pages are available and where to find the sitemap. */
export default function robots(): MetadataRoute.Robots {
    return {
        rules: {
            userAgent: "*",
            allow: "/",
            disallow: "/api/",
        },
        sitemap: new URL("/sitemap.xml", SITE_URL).toString(),
    };
}
