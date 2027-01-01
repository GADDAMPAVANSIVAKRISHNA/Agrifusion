"use client";

import React, { useMemo } from "react";
import ReactEChartsCore from "echarts-for-react/lib/core";
import * as echarts from "echarts/core";
import { LineChart } from "echarts/charts";
import {
    GridComponent,
    TooltipComponent,
    LegendComponent,
    DataZoomComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { SarObservation } from "@/lib/api";
import { tokenColor } from "@/lib/design-tokens";
import { axisLabel, baseTooltip, legendStyle, valueAxis } from "./chart-base";

echarts.use([
    LineChart,
    GridComponent,
    TooltipComponent,
    LegendComponent,
    DataZoomComponent,
    CanvasRenderer,
]);

interface SarChartProps {
    observations: SarObservation[];
    mode: "backscatter" | "rvi";
    selectedDate?: string | null;
    onDateSelect?: (date: string) => void;
    height?: number;
}

export default function SarChart({
    observations,
    mode,
    selectedDate,
    onDateSelect,
    height = 200,
}: SarChartProps) {
    const option = useMemo(() => {
        const vvColor = tokenColor("--chart-1") || "#0284c7";
        const vhColor = tokenColor("--chart-2") || "#7c3aed";
        const rviColor = tokenColor("--sig-veg") || "#16a34a";

        const series: any[] =
            mode === "backscatter"
                ? [
                      {
                          name: "VV (dB)",
                          type: "line",
                          data: observations.map((o) => [o.acquisition_date, o.vv_db_mean]),
                          smooth: 0.2,
                          symbolSize: (val: any) => (val[0] === selectedDate ? 9 : 5),
                          lineStyle: { color: vvColor, width: 2 },
                          itemStyle: { color: vvColor },
                      },
                      {
                          name: "VH (dB)",
                          type: "line",
                          data: observations.map((o) => [o.acquisition_date, o.vh_db_mean]),
                          smooth: 0.2,
                          symbolSize: (val: any) => (val[0] === selectedDate ? 9 : 5),
                          lineStyle: { color: vhColor, width: 2 },
                          itemStyle: { color: vhColor },
                      },
                  ]
                : [
                      {
                          name: "RVI (Dual-Pol)",
                          type: "line",
                          data: observations.map((o) => [o.acquisition_date, o.rvi_mean]),
                          smooth: 0.2,
                          symbolSize: (val: any) => (val[0] === selectedDate ? 9 : 5),
                          lineStyle: { color: rviColor, width: 2.2 },
                          itemStyle: { color: rviColor },
                      },
                  ];

        return {
            tooltip: {
                ...baseTooltip(),
                trigger: "axis",
            },
            legend: {
                ...legendStyle(),
                top: 0,
            },
            grid: {
                left: 44,
                right: 14,
                top: 28,
                bottom: 26,
            },
            xAxis: {
                type: "time",
                axisLabel: axisLabel(),
            },
            yAxis: valueAxis(
                mode === "backscatter"
                    ? { name: "dB" }
                    : { min: 0, max: 1.4, name: "RVI" },
            ),
            series,
        };
    }, [observations, mode, selectedDate]);

    const onEvents = useMemo(
        () => ({
            click: (params: any) => {
                if (onDateSelect && Array.isArray(params?.value) && typeof params.value[0] === "string") {
                    onDateSelect(params.value[0]);
                }
            },
        }),
        [onDateSelect],
    );

    return (
        <ReactEChartsCore
            echarts={echarts}
            option={option}
            style={{ height: `${height}px`, width: "100%" }}
            onEvents={onEvents}
            notMerge
        />
    );
}
