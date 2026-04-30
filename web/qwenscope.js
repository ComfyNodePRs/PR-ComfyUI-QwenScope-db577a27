// ComfyUI-QwenScope — frontend extension stub.
// Phase 1 keeps everything as IMAGE outputs from Python; this file is
// here so we have a registered web entrypoint for richer widgets later
// (hover tooltips on heatmap cells, click-to-pick feature, etc.).

import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "qwenscope.core",
    async beforeRegisterNodeDef(nodeType, nodeData, _app) {
        if (!nodeData?.name?.startsWith?.("QwenScope")) return;
        // Tag QwenScope nodes with a colour so they're easy to spot.
        nodeType.prototype.color = "#1f2937";
        nodeType.prototype.bgcolor = "#0f172a";
    },
});
