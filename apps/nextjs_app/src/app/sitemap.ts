import type { MetadataRoute } from "next";
import { SITE_URL } from "@/lib/site";

/** List the public landing page for search engines. Player races stay out of it. */
export default function sitemap(): MetadataRoute.Sitemap {
    return [
        {
            url: SITE_URL.toString(),
            changeFrequency: "monthly",
            priority: 1,
        },
    ];
}
