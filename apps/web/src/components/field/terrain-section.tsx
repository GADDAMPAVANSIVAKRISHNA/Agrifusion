"use client";

import React, { useCallback, useEffect, useState } from "react";
import { terrainApi, type FieldTerrain } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { Info, Loader2, Mountain, RefreshCw } from "lucide-react";
import { useTranslations } from "next-intl";

interface TerrainSectionProps {
    fieldId: string;
}

function compassDirection(deg: number | null): string {
    if (deg == null) return "Flat";
    const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
    return `${dirs[Math.round(deg / 45) % 8]} (${deg.toFixed(0)}°)`;
}

export default function TerrainSection({ fieldId }: TerrainSectionProps) {
    const t = useTranslations("terrain");
    const [terrain, setTerrain] = useState<FieldTerrain | null>(null);
    const [loading, setLoading] = useState(true);
    const [refreshing, setRefreshing] = useState(false);

    const loadTerrain = useCallback(async (force = false) => {
        if (force) setRefreshing(true);
        else setLoading(true);
        try {
            const res = force
                ? await terrainApi.refresh(fieldId)
                : await terrainApi.get(fieldId);
            setTerrain(res);
        } catch {
            // graceful fallback
        } finally {
            setLoading(false);
            setRefreshing(false);
        }
    }, [fieldId]);

    useEffect(() => {
        loadTerrain(false);
    }, [loadTerrain]);

    if (loading) {
        return <Skeleton className="h-36 w-full rounded-lg" />;
    }

    if (!terrain) {
        return null;
    }

    const aspectRad = terrain.aspect_deg != null ? (terrain.aspect_deg * Math.PI) / 180 : null;
    const arrowX = aspectRad != null ? 24 + 14 * Math.sin(aspectRad) : 24;
    const arrowY = aspectRad != null ? 24 - 14 * Math.cos(aspectRad) : 24;

    return (
        <div className="rounded-lg border bg-card p-3 shadow-sm space-y-3">
            <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                    <Mountain className="h-4 w-4 text-primary" />
                    <h4 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                        {t("title")}
                    </h4>
                </div>
                <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    className="h-6 px-2 text-[10px]"
                    onClick={() => loadTerrain(true)}
                    disabled={refreshing}
                >
                    {refreshing ? (
                        <Loader2 className="h-3 w-3 animate-spin mr-1" />
                    ) : (
                        <RefreshCw className="h-3 w-3 mr-1" />
                    )}
                    {t("refresh")}
                </Button>
            </div>

            {/* Primary elevation, slope, and aspect compass */}
            <div className="grid grid-cols-3 gap-2">
                <div className="rounded bg-surface-2 p-2">
                    <p className="text-[10px] text-muted-foreground">{t("elevation")}</p>
                    <p className="text-sm font-bold tabular-nums">
                        {terrain.elevation_m != null ? `${terrain.elevation_m.toFixed(1)} m` : "—"}
                    </p>
                    <p className="text-[9px] text-muted-foreground tabular-nums">
                        {terrain.elevation_min_m?.toFixed(0) ?? "—"}–{terrain.elevation_max_m?.toFixed(0) ?? "—"} m (Δ{terrain.relief_m?.toFixed(1) ?? "0"} m)
                    </p>
                </div>

                <div className="rounded bg-surface-2 p-2">
                    <p className="text-[10px] text-muted-foreground">{t("slope")}</p>
                    <p className="text-sm font-bold tabular-nums">
                        {terrain.slope_deg != null ? `${terrain.slope_deg.toFixed(2)}°` : "—"}
                    </p>
                    <p className="text-[9px] text-muted-foreground tabular-nums">
                        {terrain.slope_pct != null ? `${terrain.slope_pct.toFixed(1)}% grade` : ""}
                    </p>
                </div>

                <div className="rounded bg-surface-2 p-2 flex items-center justify-between gap-1">
                    <div>
                        <p className="text-[10px] text-muted-foreground">{t("aspect")}</p>
                        <p className="text-xs font-semibold tabular-nums">
                            {compassDirection(terrain.aspect_deg)}
                        </p>
                        <p className="text-[9px] text-muted-foreground tabular-nums">
                            N {terrain.northness?.toFixed(2) ?? "—"} · E {terrain.eastness?.toFixed(2) ?? "—"}
                        </p>
                    </div>
                    <svg width="36" height="36" viewBox="0 0 48 48" className="shrink-0 text-primary">
                        <circle cx="24" cy="24" r="20" fill="none" stroke="currentColor" strokeOpacity="0.25" strokeWidth="2" />
                        <text x="24" y="10" textAnchor="middle" fontSize="8" fill="currentColor" opacity="0.6">N</text>
                        {aspectRad != null && (
                            <line
                                x1="24"
                                y1="24"
                                x2={arrowX}
                                y2={arrowY}
                                stroke="currentColor"
                                strokeWidth="2.5"
                                strokeLinecap="round"
                            />
                        )}
                        <circle cx="24" cy="24" r="2.5" fill="currentColor" />
                    </svg>
                </div>
            </div>

            {/* Geomorphometry & hydrological TWI proxy */}
            <div className="grid grid-cols-4 gap-1.5 text-center">
                <div className="rounded border px-1.5 py-1">
                    <div className="text-[9px] text-muted-foreground">TRI</div>
                    <div className="text-[11px] font-semibold tabular-nums">
                        {terrain.tri_m != null ? `${terrain.tri_m.toFixed(2)} m` : "—"}
                    </div>
                </div>
                <div className="rounded border px-1.5 py-1">
                    <div className="text-[9px] text-muted-foreground">TPI (300m)</div>
                    <div className="text-[11px] font-semibold tabular-nums">
                        {terrain.tpi_300m != null ? `${terrain.tpi_300m.toFixed(2)} m` : "—"}
                    </div>
                </div>
                <div className="rounded border px-1.5 py-1">
                    <div className="text-[9px] text-muted-foreground">Curvature</div>
                    <div className="text-[11px] font-semibold tabular-nums">
                        {terrain.mean_curvature != null ? terrain.mean_curvature.toFixed(2) : "—"}
                    </div>
                </div>
                <div className="rounded border px-1.5 py-1">
                    <div className="text-[9px] text-muted-foreground">TWI proxy</div>
                    <div className="text-[11px] font-semibold tabular-nums">
                        {terrain.twi_mean != null ? terrain.twi_mean.toFixed(1) : "—"}
                    </div>
                </div>
            </div>

            <div className="flex flex-wrap gap-1.5 text-[10px]">
                {terrain.landform_class && (
                    <span className="px-2 py-0.5 rounded bg-muted text-muted-foreground capitalize">
                        {terrain.landform_class.replace(/_/g, " ")}
                    </span>
                )}
                <span className="px-2 py-0.5 rounded bg-info-subtle text-info font-mono">
                    {terrain.dem_source} · {terrain.resolution_m}m · EPSG:{terrain.crs_epsg}
                </span>
            </div>

            <div className="flex items-start gap-1.5 rounded bg-muted/60 p-2 text-[10px] text-muted-foreground">
                <Info className="h-3.5 w-3.5 mt-0.5 shrink-0" />
                <div className="space-y-0.5">
                    <p>{t("sourceNote")}</p>
                    <p>{t("twiDisclaimer")}</p>
                </div>
            </div>
        </div>
    );
}
