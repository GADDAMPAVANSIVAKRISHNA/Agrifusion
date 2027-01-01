import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
    return twMerge(clsx(inputs));
}

export function getModelPerformanceUrl(hostname?: string): string {
    const configured = process.env.NEXT_PUBLIC_MODEL_PERFORMANCE_URL;
    if (configured) return configured;
    if (hostname === "localhost" || hostname === "127.0.0.1") {
        return `http://${hostname}:8501`;
    }
    return process.env.NODE_ENV === "development" ? "http://localhost:8501" : "/model-performance";
}

